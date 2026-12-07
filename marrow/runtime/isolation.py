"""Kernel-level Linux namespace + Landlock LSM + POSIX RLIMIT sandbox isolation and storage quotas. Contract: contracts/runtime/isolation.md"""

import ctypes
import ctypes.util
import json
import os
import shutil
import signal
import subprocess
import sys

from marrow.hands import sandbox

try:
    import resource as _resource
except ImportError:
    _resource = None

_JAIL_TRAMPOLINE = """
import ctypes, ctypes.util, json, os, sys
sbx = sys.argv[1]
argv = json.loads(sys.argv[2])
libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
if libc.prctl(38, 1, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
class Attr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]
class PathBeneath(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]
READ_ONLY = (1 << 0) | (1 << 2) | (1 << 3)
RW_ALL = READ_ONLY | (1 << 1) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 12)
attr = Attr(handled_access_fs=RW_ALL)
rfd = libc.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0)
if rfd < 0:
    raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")
for p, mask in (("/", READ_ONLY), (sbx, RW_ALL)):
    fd = os.open(p, os.O_PATH | os.O_CLOEXEC)
    pb = PathBeneath(allowed_access=mask, parent_fd=fd)
    rc = libc.syscall(445, rfd, 1, ctypes.byref(pb), 0)
    os.close(fd)
    if rc != 0:
        raise OSError(ctypes.get_errno(), f"landlock_add_rule failed on {p}")
if libc.syscall(446, rfd, 0) != 0:
    raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
os.close(rfd)
os.execvp(argv[0], argv)
""".strip()

_KERNEL_CAPS = None


def kernel_isolation_capabilities():
    """Probe real support for unprivileged Linux user+net+pid namespaces and Landlock LSM ABI."""
    global _KERNEL_CAPS
    if _KERNEL_CAPS is not None:
        return dict(_KERNEL_CAPS)
    if os.name != "posix":
        _KERNEL_CAPS = {"user_net_pid_ns": False, "landlock": False, "landlock_abi": 0}
        return dict(_KERNEL_CAPS)

    ns_ok = False
    unshare_bin = shutil.which("unshare")
    if unshare_bin:
        try:
            r = subprocess.run(
                [unshare_bin, "--user", "--net", "--pid", "--fork", "true"],
                capture_output=True,
                timeout=3.0,
                check=False,
            )
            ns_ok = r.returncode == 0
        except OSError:
            ns_ok = False

    ll_abi = 0
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        abi = libc.syscall(444, 0, 0, 1)  # LANDLOCK_CREATE_RULESET_VERSION
        if abi >= 1:
            ll_abi = int(abi)
    except (OSError, AttributeError):
        ll_abi = 0

    _KERNEL_CAPS = {"user_net_pid_ns": ns_ok, "landlock": ll_abi >= 1, "landlock_abi": ll_abi}
    return dict(_KERNEL_CAPS)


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
    kernel_sandbox=True,
):
    """Execute `argv` inside confined sandbox with Linux namespaces + Landlock LSM (when supported), POSIX RLIMITs, and clean env."""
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

    caps = kernel_isolation_capabilities()
    launch_argv = list(argv)
    iso_level = "posix_rlimit"
    if kernel_sandbox and (caps["user_net_pid_ns"] or caps["landlock"]):
        if caps["landlock"]:
            launch_argv = [
                sys.executable,
                "-B",
                "-E",
                "-s",
                "-c",
                _JAIL_TRAMPOLINE,
                str(work_dir),
                json.dumps(list(argv)),
            ]
        if caps["user_net_pid_ns"]:
            unshare_bin = shutil.which("unshare")
            launch_argv = [unshare_bin, "--user", "--net", "--pid", "--fork"] + launch_argv
        iso_level = (
            "kernel_namespace_landlock"
            if (caps["user_net_pid_ns"] and caps["landlock"])
            else ("kernel_landlock" if caps["landlock"] else "kernel_namespace")
        )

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
        launch_argv,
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
            "isolation_level": iso_level,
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
            "isolation_level": iso_level,
            "stdout": stdout,
            "stderr": stderr,
            "cwd": str(work_dir),
        }
