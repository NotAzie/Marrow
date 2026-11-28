# core/state.py

**Purpose:** Hold the whole organism in one object, so a tick can be checkpointed and restored without loss.

**Signature:** `class State(drives, memory_ref, self_model, goal_queue, tick, seed)`

**Inputs:**
- `drives` — dict[str, float], drive name to level in [0.0, 1.0].
- `memory_ref` — str, id/handle pointing at the memory store owned by `memory/`.
- `self_model` — dict, JSON-native snapshot owned by `self/model.py`.
- `goal_queue` — list of JSON-native goal records, ordered; index 0 is next.
- `tick` — int, monotonic tick counter, >= 0.
- `seed` — int, seed the run was started with.

**Outputs:** A `State` instance whose attributes are exactly those six names. No methods beyond the constructor are part of the contract.

**Failure modes:** non-JSON-native value in any field (rejected at construction); unknown keyword argument (TypeError); `tick < 0` or non-int (rejected); `drives` value outside [0.0, 1.0] (rejected).

**Invariant:** State is JSON-serializable and fully round-trips. Serializing the six attributes, then reconstructing `State(**restored)` yields an equal state: same keys, same values, same order in `goal_queue`, nothing dropped or coerced.
