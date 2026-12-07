"""CPU/memory profiler (`cProfile` + `tracemalloc`), O(log N) checkpoint bisector, replay verifier, and debug bundle exporter. Contract: contracts/runtime/diagnostics.md"""

import cProfile
import json
import pstats
import time
import tracemalloc
from pathlib import Path

from marrow.hands import checkpoint
from marrow.runtime.transactions import _root_env
from marrow.runtime.versioning import diff_states, state_digest
from marrow.storage import atomic_write_text, mkdir_durable


def profile_callable(fn, args=(), kwargs=None, top_n=10):
    """Profile `fn(*args, **kwargs)` with `cProfile` and `tracemalloc`; return result, CPU hotspots, and memory peak."""
    if not callable(fn):
        raise ValueError("fn must be callable")
    if top_n < 1:
        raise ValueError("top_n must be >= 1")
    prof = cProfile.Profile()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    before_cur, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    t0 = time.monotonic()
    prof.enable()
    try:
        result = fn(*args, **(kwargs or {}))
    finally:
        prof.disable()
        elapsed = max(0.0, time.monotonic() - t0)
        after_cur, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

    stats = pstats.Stats(prof)
    rows = []
    for func_key, val in stats.stats.items():
        cc, nc, tt, ct, _ = val
        rows.append({
            "file": Path(func_key[0]).name if func_key[0] != "~" else "~",
            "line": int(func_key[1]),
            "func": str(func_key[2]),
            "calls": int(nc),
            "prim_calls": int(cc),
            "tottime_s": round(tt, 6),
            "cumtime_s": round(ct, 6),
        })
    rows.sort(key=lambda r: (-r["cumtime_s"], -r["tottime_s"], r["func"]))
    return {
        "result": result,
        "elapsed_s": elapsed,
        "memory_delta_bytes": int(after_cur - before_cur),
        "memory_peak_bytes": int(peak_bytes),
        "top_hotspots": rows[: int(top_n)],
    }


def diff_checkpoints(cp_a, cp_b):
    """Compare State fields and file manifests across two retained checkpoint ids."""
    rec_a = checkpoint._load(cp_a)
    rec_b = checkpoint._load(cp_b)
    st_diff = diff_states(rec_a["state"], rec_b["state"])
    file_diffs = {}
    for root_name in sorted(set(rec_a["roots"]) | set(rec_b["roots"])):
        fa = rec_a["roots"].get(root_name, {})
        fb = rec_b["roots"].get(root_name, {})
        added = sorted(k for k in fb if k not in fa)
        removed = sorted(k for k in fa if k not in fb)
        modified = sorted(k for k in fa if k in fb and fa[k] != fb[k])
        if added or removed or modified:
            file_diffs[root_name] = {"added": added, "removed": removed, "modified": modified}
    return {
        "cp_a": cp_a,
        "cp_b": cp_b,
        "state_diff": st_diff,
        "file_diffs": file_diffs,
    }


def bisect_checkpoints(cp_ids, predicate_fn):
    """Binary-search ordered `cp_ids` in O(log N) probes to locate the first checkpoint where `predicate_fn(record)` fails."""
    if not cp_ids or not callable(predicate_fn):
        raise ValueError("cp_ids non-empty and callable predicate_fn required")
    lo, hi = 0, len(cp_ids) - 1
    first_bad = None
    probes = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        probes += 1
        rec = checkpoint._load(cp_ids[mid])
        if bool(predicate_fn(rec)):
            lo = mid + 1
        else:
            first_bad = cp_ids[mid]
            hi = mid - 1
    return {"first_failing_checkpoint": first_bad, "probes": probes, "total_checkpoints": len(cp_ids)}


def verify_event_replay(genesis_state, event_records, apply_fn, expected_final_digest):
    """Deterministically reconstruct final state from `(genesis_state, event_records)` and verify canonical digest."""
    if not callable(apply_fn):
        raise ValueError("apply_fn must be callable")
    state = genesis_state
    for ev in event_records:
        state = apply_fn(state, ev)
    actual_digest = state_digest(state)
    return {
        "matched": actual_digest == expected_final_digest,
        "expected_digest": expected_final_digest,
        "actual_digest": actual_digest,
        "events_applied": len(event_records),
    }


def export_debug_bundle(out_dir, kernel=None):
    """Write a post-mortem diagnostics bundle (logs, telemetry, spans, dead letters, checkpoints, intent)."""
    target = Path(out_dir)
    mkdir_durable(target)
    if kernel is not None:
        with _root_env(kernel.data_root, kernel.sandbox_root):
            bundle = {
                "checkpoints": checkpoint.list(),
                "protected_checkpoint": checkpoint.protected(),
            }
        bundle["kernel_status"] = kernel.status()
        bundle["telemetry"] = kernel.metrics.snapshot()
        bundle["recent_spans"] = kernel.tracer.spans(limit=100)
        bundle["recent_logs"] = kernel.logger.tail(n=200)
        bundle["dead_letters"] = kernel.events.dead_letters()
        bundle["scheduler"] = kernel.scheduler.status()
        bundle["plugins"] = kernel.plugins.status()
    else:
        bundle = {
            "checkpoints": checkpoint.list(),
            "protected_checkpoint": checkpoint.protected(),
        }
    bundle_path = target / "debug_bundle.json"
    atomic_write_text(bundle_path, json.dumps(bundle, sort_keys=True, indent=2, allow_nan=False))
    return {"bundle_path": str(bundle_path), "bundle": bundle}
