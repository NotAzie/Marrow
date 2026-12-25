"""Cloud-native Colab + Google Drive experiment tracking & reproducibility manifest."""

from __future__ import annotations

import datetime
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any


WORKSPACE_SUBDIRS = (
    "datasets",
    "checkpoints",
    "models",
    "benchmarks",
    "figures",
    "profiling",
    "experiments",
    "artifacts",
)


def resolve_drive_workspace(drive_root: str | os.PathLike[str] | None = None) -> Path:
    """Resolve persistent experiment workspace (Google Drive on Colab, or explicit override)."""
    if drive_root is not None:
        root = Path(drive_root)
    elif os.environ.get("MARROW_DRIVE_ROOT"):
        root = Path(os.environ["MARROW_DRIVE_ROOT"])
    elif Path("/content/drive/MyDrive").exists():
        root = Path("/content/drive/MyDrive/MARROW_Cloud")
    else:
        root = Path.cwd() / "cloud_artifacts"
    root.mkdir(parents=True, exist_ok=True)
    for sub in WORKSPACE_SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _cmd_out(cmd: list[str]) -> str | None:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else None
    except Exception:
        return None


def collect_runtime_metadata(repo_root: Path | None = None) -> dict[str, Any]:
    """Capture hardware, OS, Python, git commit, and GPU specs for full reproducibility."""
    repo = repo_root or Path(__file__).resolve().parents[2]
    gpu_info = _cmd_out(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    git_sha = _cmd_out(["git", "-C", str(repo), "rev-parse", "HEAD"])
    git_dirty = bool(_cmd_out(["git", "-C", str(repo), "status", "--porcelain"]))
    mem_total_kb = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    mem_total_kb = int(parts[1])
                break
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hostname": platform.node(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(mem_total_kb / (1024 * 1024), 2) if mem_total_kb else None,
        "gpu": gpu_info,
        "python_version": sys.version.split()[0],
        "executable": sys.executable,
        "in_colab": Path("/content").exists() and "COLAB_RELEASE_TAG" in os.environ,
        "git_commit": git_sha,
        "git_dirty": git_dirty,
    }


class ExperimentTracker:
    """Writes reproducible run manifests and links large artifacts directly to Google Drive."""

    def __init__(
        self,
        experiment_name: str,
        *,
        drive_root: str | os.PathLike[str] | None = None,
        seeds: list[int] | tuple[int, ...] = (),
        hyperparameters: dict[str, Any] | None = None,
        dataset: str | None = None,
        run_id: str | None = None,
    ):
        self.experiment_name = str(experiment_name).strip()
        if not self.experiment_name:
            raise ValueError("experiment_name must be non-empty")
        self.workspace = resolve_drive_workspace(drive_root)
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = run_id or f"{ts}_{uuid.uuid4().hex[:8]}"
        self.run_dir = self.workspace / "experiments" / self.experiment_name / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.runtime = collect_runtime_metadata()
        self.seeds = [int(s) for s in seeds]
        self.hyperparameters = dict(hyperparameters or {})
        self.dataset = dataset
        self._t0 = time.perf_counter()
        self._artifacts: dict[str, str] = {}

    def register_artifact(self, key: str, local_or_drive_path: str | os.PathLike[str], subdir: str = "artifacts") -> Path:
        """Store or link an artifact inside Drive workspace and record it in the run manifest."""
        src = Path(local_or_drive_path)
        if not src.exists():
            raise FileNotFoundError(f"artifact missing: {src}")
        target_dir = self.workspace / subdir / self.experiment_name / self.run_id
        target_dir.mkdir(parents=True, exist_ok=True)
        dst = target_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        self._artifacts[str(key)] = str(dst)
        return dst

    def finalize(
        self,
        *,
        metrics: dict[str, Any],
        statistical_analyses: dict[str, Any] | None = None,
        notes: str | None = None,
    ) -> Path:
        """Flush complete atomic JSON manifest to Google Drive."""
        elapsed = time.perf_counter() - self._t0
        usage = resource.getrusage(resource.RUSAGE_SELF)
        manifest = {
            "experiment_name": self.experiment_name,
            "run_id": self.run_id,
            "runtime": self.runtime,
            "dataset": self.dataset,
            "seeds": self.seeds,
            "hyperparameters": self.hyperparameters,
            "execution_time_sec": round(elapsed, 4),
            "peak_rss_mb": round(usage.ru_maxrss / 1024.0, 2),
            "metrics": metrics,
            "statistical_analyses": statistical_analyses or {},
            "artifacts": dict(self._artifacts),
            "notes": notes,
        }
        out_path = self.run_dir / "manifest.json"
        tmp_path = self.run_dir / "manifest.json.tmp"
        tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        tmp_path.replace(out_path)
        return out_path
