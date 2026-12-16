# memory/stores.py

**Purpose:** Provide multi-store short- and long-term substrates (`SensoryMemory`, `WorkingMemory`, `ProceduralMemory`, and hash-chained `AutobiographicalMemory`).

**Signature:**
- `SensoryItem(item_id, modality, payload, salience, created_tick, expires_tick, vsa_vector=None)`
- `SensoryMemory(capacity=32, modality_tau=None)`
- `WorkingSlot(slot_id, chunk_key, content, activation, goal_relevance, bound_ids, last_refresh_tick, vsa_vector=None)`
- `WorkingMemory(capacity=5, refresh_decay=0.12)`
- `ProceduralEntry(skill_id, name, preconditions, steps, effects, alpha, beta, executions, successes, steps_ema, automaticity, streak, last_tick, sha256)`
- `ProceduralMemory(auto_k=0.35)`
- `AutobiographicalEntry(entry_id, tick, epoch, kind, summary, themes, causal_refs, milestone, importance, prev_hash, sha256)`
- `AutobiographicalMemory(recent_limit=32)`

**Inputs:** Modality percepts, chunk keys, procedural outcomes, and monotonic autobiographical timeline entries.

**Outputs:** Decayed sensory buffers, bounded working slots, Beta-tracked procedures with automaticity scores, and tamper-detectable JSON-serializable states.

**Failure modes:** Non-finite floats, negative or boolean ticks, inverted ranges, unknown skill IDs, non-monotonic autobiographical ticks, or broken checksums raise `ValueError` or `KeyError`.

**Invariant:** Pure Python stdlib, bounded slot capacities, strict cryptographic SHA-256 chain verification on autobiographical and procedural stores, and zero `random` usage.
