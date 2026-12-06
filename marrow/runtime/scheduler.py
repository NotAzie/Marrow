"""Deterministic simulated clock, hierarchical split-seed RNG, DAG/EDF/cron scheduler, and token-bucket rate limiter. Contract: contracts/runtime/scheduler.md"""

import hashlib
import heapq
import math

from marrow.core.rng import Rng


class SimulatedClock:
    """Deterministic monotonic virtual clock advancing strictly via scheduled events."""

    def __init__(self, start=0.0):
        if isinstance(start, bool) or not isinstance(start, (int, float)) or not math.isfinite(start) or start < 0.0:
            raise ValueError("start time must be finite and >= 0")
        self._now = float(start)

    def now(self):
        return self._now

    def elapsed(self, since):
        if isinstance(since, bool) or not isinstance(since, (int, float)) or not math.isfinite(since):
            raise ValueError("since must be finite")
        return max(0.0, self._now - float(since))

    def advance_to(self, target_time):
        t = float(target_time)
        if t < self._now:
            raise ValueError(f"cannot move virtual clock backwards: {t} < {self._now}")
        self._now = t
        return self._now

    def advance_by(self, dt):
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt < 0.0:
            raise ValueError("dt must be >= 0")
        self._now += float(dt)
        return self._now


def split_seed(parent_seed, *labels):
    """Derive an independent deterministic 63-bit integer seed via SHA-256."""
    if isinstance(parent_seed, bool) or not isinstance(parent_seed, int):
        raise TypeError("parent_seed must be an int")
    material = "|".join([str(parent_seed)] + [str(lbl) for lbl in labels]).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


class Scheduler:
    """Deterministic Priority + EDF + DAG + Recurring + Token-Bucket Rate-Limited Scheduler."""

    def __init__(self, clock=None, rate_limit_per_sec=None, max_burst=None, age_boost_per_sec=0.0):
        self.clock = SimulatedClock(0.0) if clock is None else clock
        if rate_limit_per_sec is not None and rate_limit_per_sec <= 0:
            raise ValueError("rate_limit_per_sec must be > 0")
        self.rate_limit_per_sec = float(rate_limit_per_sec) if rate_limit_per_sec is not None else None
        self.max_burst = float(max_burst if max_burst is not None else (rate_limit_per_sec or 1.0))
        self._tokens = self.max_burst
        self._last_refill = self.clock.now()
        self.age_boost_per_sec = float(age_boost_per_sec)

        self._seq = 0
        self._tasks = {}
        self._completed = set()
        self._failed = {}
        self._cancelled = set()
        self._history = []

    def schedule(
        self,
        fn,
        name="task",
        delay=0.0,
        priority=10,
        deadline=None,
        interval=None,
        depends_on=(),
        max_retries=0,
        backoff_base=1.0,
        seed=None,
    ):
        """Enqueue a callable task supporting delay, priority, EDF deadline, interval, DAG deps, and retries."""
        if not callable(fn):
            raise ValueError("fn must be callable")
        if delay < 0 or (interval is not None and interval <= 0) or max_retries < 0:
            raise ValueError("invalid delay/interval/max_retries")
        self._seq += 1
        tid = f"task-{self._seq}"
        now = self.clock.now()
        self._tasks[tid] = {
            "id": tid,
            "name": str(name),
            "fn": fn,
            "run_at": now + float(delay),
            "enqueued_at": now,
            "priority": int(priority),
            "deadline": float(deadline) if deadline is not None else None,
            "interval": float(interval) if interval is not None else None,
            "depends_on": tuple(depends_on),
            "max_retries": int(max_retries),
            "retries": 0,
            "backoff_base": float(backoff_base),
            "seq": self._seq,
            "seed": split_seed(seed if seed is not None else 0, "sched", tid) if seed is not None else None,
        }
        return tid

    def cancel(self, task_id):
        """Cancel pending task `task_id`; returns True if cancelled."""
        if task_id in self._tasks:
            del self._tasks[task_id]
            self._cancelled.add(task_id)
            return True
        return False

    def _refill_tokens(self):
        if self.rate_limit_per_sec is None:
            return
        now = self.clock.now()
        dt = max(0.0, now - self._last_refill)
        self._tokens = min(self.max_burst, self._tokens + dt * self.rate_limit_per_sec)
        self._last_refill = now

    def _next_ready(self):
        now = self.clock.now()
        eligible = [
            t
            for t in self._tasks.values()
            if all(dep in self._completed for dep in t["depends_on"])
            and not any(dep in self._failed or dep in self._cancelled for dep in t["depends_on"])
        ]
        if not eligible:
            # Propagate dependency failures/cancellations cleanly.
            blocked = [
                tid
                for tid, t in list(self._tasks.items())
                if any(dep in self._failed or dep in self._cancelled for dep in t["depends_on"])
            ]
            for tid in blocked:
                self._failed[tid] = "dependency_failed"
                del self._tasks[tid]
            return None

        ready = [t for t in eligible if t["run_at"] <= now + 1e-12]
        if not ready:
            earliest = min(t["run_at"] for t in eligible)
            return ("ADVANCE", earliest)

        if self.rate_limit_per_sec is not None:
            self._refill_tokens()
            if self._tokens < 1.0:
                wait = (1.0 - self._tokens) / self.rate_limit_per_sec
                return ("ADVANCE", now + wait)

        def _sort_key(t):
            age = max(0.0, now - t["enqueued_at"])
            eff_prio = t["priority"] - self.age_boost_per_sec * age
            dl = t["deadline"] if t["deadline"] is not None else float("inf")
            return (eff_prio, dl, t["seq"])

        ready.sort(key=_sort_key)
        return ("RUN", ready[0])

    def step(self):
        """Execute at most one ready task, advancing simulated clock if idle."""
        decision = self._next_ready()
        if decision is None:
            return None
        kind, payload = decision
        if kind == "ADVANCE":
            if hasattr(self.clock, "advance_to"):
                self.clock.advance_to(payload)
            decision = self._next_ready()
            if decision is None or decision[0] != "RUN":
                return None
            _, task = decision
        else:
            task = payload

        tid = task["id"]
        if self.rate_limit_per_sec is not None:
            self._refill_tokens()
            self._tokens = max(0.0, self._tokens - 1.0)

        now = self.clock.now()
        try:
            task_rng = Rng(task["seed"]) if task["seed"] is not None else None
            out = task["fn"](task_rng) if task_rng is not None else task["fn"]()
            entry = {
                "task_id": tid,
                "name": task["name"],
                "run_at": now,
                "status": "ok",
                "attempt": task["retries"] + 1,
                "result": out,
            }
            self._history.append(entry)
            if task["interval"] is not None:
                task["run_at"] = now + task["interval"]
                task["enqueued_at"] = now
                task["retries"] = 0
            else:
                self._completed.add(tid)
                del self._tasks[tid]
            return entry
        except Exception as exc:
            if task["retries"] < task["max_retries"]:
                task["retries"] += 1
                backoff = task["backoff_base"] * (2 ** (task["retries"] - 1))
                task["run_at"] = now + backoff
                entry = {
                    "task_id": tid,
                    "name": task["name"],
                    "run_at": now,
                    "status": "retry_scheduled",
                    "attempt": task["retries"],
                    "error": f"{type(exc).__name__}: {exc}",
                }
                self._history.append(entry)
                return entry
            del self._tasks[tid]
            self._failed[tid] = f"{type(exc).__name__}: {exc}"
            entry = {
                "task_id": tid,
                "name": task["name"],
                "run_at": now,
                "status": "failed",
                "attempt": task["retries"] + 1,
                "error": self._failed[tid],
            }
            self._history.append(entry)
            return entry

    def run_until(self, end_time=None, max_tasks=1000):
        """Run scheduled tasks deterministically until queue empty, `end_time`, or `max_tasks`."""
        ran = []
        limit = int(max_tasks)
        while len(ran) < limit:
            dec = self._next_ready()
            if dec is None:
                break
            if dec[0] == "ADVANCE" and end_time is not None and dec[1] > end_time + 1e-12:
                if hasattr(self.clock, "advance_to"):
                    self.clock.advance_to(end_time)
                break
            row = self.step()
            if row is None:
                break
            ran.append(row)
        return ran

    def status(self):
        """Return queue depth, completed count, failed map, and execution count."""
        return {
            "pending": len(self._tasks),
            "completed": len(self._completed),
            "failed": dict(self._failed),
            "cancelled": len(self._cancelled),
            "executed": len(self._history),
            "sim_time": self.clock.now(),
        }
