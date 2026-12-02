# body/health.md

**Purpose:** Report whether the organism is fit to keep running.

**Signature:** `sample() -> metrics`, `degraded() -> bool`

**Inputs:** none (reads current process and organism vitals).

**Outputs:** `sample` returns `{"memory_bytes", "tick_seconds", "error_rate", "consecutive_failures", "queue_depth"}`; `degraded` returns True when any metric is past its threshold.

**Store:** `$MARROW_DATA/vitals.json`, written by whoever runs the tick loop, read by `sample`; unknown keys are dropped and `memory_bytes` is measured from the process itself (`ru_maxrss`, None where the platform has no `resource` module). Metrics not recorded are None, never zero.

**Thresholds:** memory above 2 GiB, a tick longer than 5 s, error rate above 0.5, 3 or more consecutive failures, or more than 50 queued goals. A None metric is never counted as past its threshold.

**Failure modes:** vitals unavailable (metrics entry is None, never a fabricated number); a corrupt vitals record, including non-finite or unrepresentable metrics (ValueError); `degraded` with no sample yet (RuntimeError — it does not guess).

**Invariant:** `degraded` is a read-only judgement: it reports on state and never changes it, and a healthy system is never reported degraded twice for the same sample.
