# memory/index.md

**Purpose:** Fast term lookup over episodic history, treated as disposable cache.

**Signature:** `build(entries)`, `lookup(terms)`

**Inputs:** `entries` — iterable of episodic entries; `terms` — list of terms to match.

**Outputs:** `build` returns the index as `{"terms": {term: [id, ...]}, "ids": [...]}`; `lookup(terms)` returns ids of entries matching any term, best match first (number of matched terms, then id).

**Model:** the index is held in memory only and never written to disk — there is nothing to migrate, and a restart simply requires a rebuild. Each entry's id is its `id` field when it carries one, otherwise a stable BLAKE2b content hash, so identical input yields an identical index. A rebuild replaces the previous index only after the new one is complete; a failed build discards the partial result and leaves the old index in place. `lookup` before any build in the process raises `RuntimeError`.

**Failure modes:** building from a partially read iterable (ValueError, index discarded); lookup before build (RuntimeError); unreadable store (OSError propagates).

**Invariant:** Rebuildable from episodic at any time. The index holds nothing that cannot be recomputed from `memory/episodic.py`; deleting it and calling `build` again yields an equivalent index, and no fact exists only here.
