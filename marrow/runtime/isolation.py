"""POSIX RLIMIT/process-group isolated subprocess runner and sandbox quota enforcement. Contract: contracts/runtime/isolation.md"""

import os
import signal
import subprocess
from pathlib import Path

from marrow.hands import sandbox

try:
    import resource as _resource
except ImportError:
    _resource = None


class SandboxQuota:
    """Enforce maximum file count and total byte storage inside the confined sandbox root."""

    def __init__(self, max_files=512, max_total_bytes=64 * 1024 * 1024):
        if max_files < 1 or max_total_bytes < 1:
            raise ValueError("max_files and max_total_bytes must be >= 1")
        self.max_files = int(max_files)
        self.max_total_bytes = int(max_total_bytes)

    def usage(self):
        """Return `(file_count, total_bytes)` under confined sandbox root."""
        root = sandbox.confine(".")
        if not root.is_dir():
            return {"files": 0, "bytes": 0, "ok": True}
        files = 0
        total_bytes = 0
        for p in root.rglob("*"):
            if p.is_file() and not p.is_symlink():
                files += 1
                total_bytes += p.stat().st_size
        return {
            "files": files,
            "bytes": total_bytes,
            "ok": files <= self.max_files and total_bytes <= self.max_total_bytes,
        }

    def enforce(self):
        """Raise `RuntimeError` if file count or byte quota is exceeded."""
        report = self.usage()
        if not report["ok"]:
            raise RuntimeError(
                f"sandbox quota exceeded: {report['files']}/{self.max_files} files, "
                f"{report['bytes']}/{self.max_total_bytes} bytes"
            )
        return report


def run_isolated(
    argv,
    cwd=None,
    timeout=10.0,
    cpu_seconds=5,
    memory_mb=256,
    max_file_mb=16,
    max_fds=64,
):
    """Execute `argv` inside confined sandbox directory with POSIX RLIMIT caps, stripped env, and process-group kill."""
    if not isinstance(argv, (list, tuple)) or not argv or not all(isinstance(x, str) and x for x in argv):
        raise ValueError("argv must be a non-empty sequence of non-empty strings")
    if timeout <= 0 or cpu_seconds < 1 or memory_mb < 16 or max_file_mb < 1 or max_fds < 16:
        raise ValueError("invalid isolation resource limits")

    work_dir = sandbox.confine(cwd or ".")
    work_dir.mkdir(parents=True, exist_ok=True)
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(work_dir),
        "TMPDIR": str(work_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }

    def _apply_limits():
        if _resource is None:
            return
        _resource.setrlimit(_resource.RLIMIT_CPU, (int(cpu_seconds), int(cpu_seconds)))
        mem_bytes = int(memory_mb) * 1024 * 1024
        _resource.setrlimit(_resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        f_bytes = int(max_file_mb) * 1024 * 1024
        _resource.setrlimit(_resource.RLIMIT_FSIZE, (f_bytes, f_bytes))
        _resource.setrlimit(_resource.RLIMIT_NOFILE, (int(max_fds), int(max_fds)))

    proc = subprocess.Popen(
        list(argv),
        cwd=str(work_dir),
        env=clean_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        close_fds=True,
        start_new_session=True,
        preexec_fn=_apply_limits if os.name == "posix" else None,
    )
    try:
        stdout, stderr = proc.communicate(timeout=float(timeout))
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "timed_out": False,
            "stdout": stdout,
            "stderr": stderr,
            "cwd": str(work_dir),
        }
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        stdout, stderr = proc.communicate()
        return {
            "ok": False,
            "returncode": -9,
            "timed_out": True,
            "stdout": stdout,
            "stderr": stderr,
            "cwd": str(work_dir),
        }
