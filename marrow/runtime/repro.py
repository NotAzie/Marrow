"""Deterministic execution manifest capture and multi-run bit-exact reproducibility verification. Contract: contracts/runtime/repro.md"""

import hashlib
import json
import platform
import sys
from pathlib import Path

from marrow.runtime.versioning import DB_SCHEMA_VERSION, RUNTIME_VERSION, STATE_SCHEMA_VERSION


def _codebase_digest(root_dir):
    root = Path(root_dir)
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        if "__pycache__" in rel:
            continue
        h.update(rel.encode("utf-8"))
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def capture_manifest(seed=7, config=None, code_root=None):
    """Capture complete runtime, schema, platform, codebase SHA-256, and config reproducibility manifest."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")
    root = Path(__file__).resolve().parents[1] if code_root is None else Path(code_root)
    safe_cfg = json.loads(json.dumps(config or {}, sort_keys=True, allow_nan=False))
    manifest = {
        "runtime_version": RUNTIME_VERSION,
        "state_schema_version": STATE_SCHEMA_VERSION,
        "db_schema_version": DB_SCHEMA_VERSION,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": seed,
        "code_sha256": _codebase_digest(root),
        "config": safe_cfg,
    }
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    return manifest


def verify_reproducibility(run_fn, seed=7, repeats=2):
    """Execute `run_fn(seed)` independently `repeats` times and assert bit-exact JSON digest equality."""
    if not callable(run_fn):
        raise ValueError("run_fn must be callable")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
        raise ValueError("repeats must be an int >= 2")
    digests = []
    outputs = []
    for _ in range(repeats):
        out = run_fn(seed)
        canon = json.dumps(out, sort_keys=True, allow_nan=False).encode("utf-8")
        digests.append(hashlib.sha256(canon).hexdigest())
        outputs.append(out)
    identical = len(set(digests)) == 1
    return {
        "reproducible": identical,
        "repeats": repeats,
        "seed": seed,
        "digests": digests,
        "sample_output": outputs[0],
    }
