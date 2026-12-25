"""Cloud-native continuous asynchronous cognitive organism daemon. Contract: contracts/continuous_organism.md"""

import json
import os
import threading
import time
from pathlib import Path


class ContinuousCognitiveDaemon:
    """Long-lived concurrent wrapper orchestrating foreground action alongside continuous background consolidation, calibration auditing, and autonomous research."""

    def __init__(
        self,
        organism,
        telemetry_dir=None,
        consolidate_interval_s=0.05,
        audit_interval_s=0.10,
        research_fn=None,
        research_interval_s=1.0,
    ):
        if organism is None:
            raise ValueError("organism must not be None")
        self.organism = organism
        self.consolidate_interval_s = max(0.005, float(consolidate_interval_s))
        self.audit_interval_s = max(0.01, float(audit_interval_s))
        self.research_fn = research_fn
        self.research_interval_s = max(0.05, float(research_interval_s))

        if telemetry_dir is not None:
            self.telemetry_dir = Path(telemetry_dir)
        else:
            drive_root = os.environ.get("MARROW_DRIVE_ROOT", "").strip()
            if drive_root:
                self.telemetry_dir = Path(drive_root) / "experiments" / "continuous_daemon" / f"seed_{getattr(organism, 'seed', 0)}"
            else:
                self.telemetry_dir = Path(getattr(organism, "data_root", ".")) / "continuous_daemon"
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)
        self.telemetry_path = self.telemetry_dir / "daemon_telemetry.jsonl"
        self.research_path = self.telemetry_dir / "research_results.jsonl"

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._work_event = threading.Event()
        self._threads = []
        self._running = False

        self._pending_episodes = 0
        self._consolidation_cycles = 0
        self._audit_cycles = 0
        self._research_cycles = 0
        self._foreground_episodes = 0
        self._errors = []

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()

    def start(self):
        if self._running:
            return
        self._stop_event.clear()
        self._pause_event.clear()
        self._running = True

        t_cons = threading.Thread(target=self._consolidation_loop, name="marrow-consolidation", daemon=True)
        t_audit = threading.Thread(target=self._audit_loop, name="marrow-calibration-audit", daemon=True)
        self._threads = [t_cons, t_audit]
        if self.research_fn is not None:
            t_res = threading.Thread(target=self._research_loop, name="marrow-autonomous-research", daemon=True)
            self._threads.append(t_res)
        for t in self._threads:
            t.start()

    def stop(self, timeout_s=5.0):
        if not self._running and not self._threads:
            return
        self._stop_event.set()
        self._work_event.set()
        for t in self._threads:
            t.join(timeout=max(0.1, float(timeout_s)))
        self._threads = []
        self._running = False

    def pause(self):
        self._pause_event.set()

    def resume(self):
        self._pause_event.clear()
        self._work_event.set()

    def notify_episode(self):
        with self._lock:
            self._pending_episodes += 1
        self._work_event.set()

    def run_episode(self, env, episode_idx=0, state=None, seed=None, regime="train", **kwargs):
        """Execute a foreground episode under state lock and asynchronously trigger background consolidation."""
        with self._lock:
            res = self.organism.run_episode(env, episode_idx=episode_idx, state=state, seed=seed, regime=regime, **kwargs)
            self._foreground_episodes += 1
            self._pending_episodes += 1
        self._work_event.set()
        return res

    def _append_jsonl(self, path, payload):
        line = json.dumps(payload, sort_keys=True) + "\n"
        with self._lock:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line)

    def _consolidation_loop(self):
        while not self._stop_event.is_set():
            self._work_event.wait(timeout=self.consolidate_interval_s)
            self._work_event.clear()
            if self._stop_event.is_set():
                break
            if self._pause_event.is_set():
                continue
            do_work = False
            with self._lock:
                if self._pending_episodes > 0:
                    self._pending_episodes = 0
                    do_work = True
            if do_work:
                try:
                    with self._lock:
                        self.organism.consolidate()
                        self._consolidation_cycles += 1
                except Exception as exc:
                    with self._lock:
                        self._errors.append({"worker": "consolidation", "error": repr(exc), "ts": time.time()})

    def _audit_loop(self):
        while not self._stop_event.is_set():
            if self._stop_event.wait(timeout=self.audit_interval_s):
                break
            if self._pause_event.is_set():
                continue
            try:
                with self._lock:
                    wm_cal = self.organism.world_model.calibration_report()
                    repair_rep = self.organism.self_repair() if hasattr(self.organism, "self_repair") else {"chain_ok": True, "corruptions_detected": 0}
                    diag = {
                        "ts": time.time(),
                        "audit_cycle": self._audit_cycles + 1,
                        "foreground_episodes": self._foreground_episodes,
                        "consolidation_cycles": self._consolidation_cycles,
                        "chain_ok": bool(repair_rep.get("chain_ok", True)),
                        "repairs_applied": int(repair_rep.get("corruptions_detected", 0)),
                        "discrete_brier": wm_cal.get("discrete_brier"),
                        "discrete_ece": wm_cal.get("discrete_ece"),
                        "continuous_ci95": wm_cal.get("continuous_ci95_coverage"),
                    }
                    self._audit_cycles += 1
                self._append_jsonl(self.telemetry_path, diag)
            except Exception as exc:
                with self._lock:
                    self._errors.append({"worker": "audit", "error": repr(exc), "ts": time.time()})

    def _research_loop(self):
        while not self._stop_event.is_set():
            if self._stop_event.wait(timeout=self.research_interval_s):
                break
            if self._pause_event.is_set() or self.research_fn is None:
                continue
            try:
                res = self.research_fn(self.organism)
                with self._lock:
                    self._research_cycles += 1
                    cycle = self._research_cycles
                self._append_jsonl(self.research_path, {"ts": time.time(), "research_cycle": cycle, "result": res})
            except Exception as exc:
                with self._lock:
                    self._errors.append({"worker": "research", "error": repr(exc), "ts": time.time()})

    def status(self):
        with self._lock:
            return {
                "running": self._running,
                "paused": self._pause_event.is_set(),
                "foreground_episodes": self._foreground_episodes,
                "pending_episodes": self._pending_episodes,
                "consolidation_cycles": self._consolidation_cycles,
                "audit_cycles": self._audit_cycles,
                "research_cycles": self._research_cycles,
                "telemetry_path": str(self.telemetry_path),
                "errors": list(self._errors),
            }
