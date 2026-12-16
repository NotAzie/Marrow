# memory/semantic.md

**Purpose:** Store durable facts, each traceable to where it came from.

**Signature:** `write(fact, source) -> fact_id`, `get(fact_id) -> fact | None`, `query(terms, k)`, `contains(statement)`, `prune(threshold)`, `fingerprint() -> {count, sha256}`

**Inputs:** `fact` — JSON-native statement; `source` — non-empty source id (episodic entry id, URL, arxiv id, or user message id); `fact_id` — non-empty stored fact id; `terms` — list of search terms; `k` — int > 0 max results; `statement` — exact non-empty fact statement; `threshold` — float confidence floor in [0.0, 1.0].

**Store:** `$MARROW_DATA/semantic.json`, default `marrow/data/semantic.json`; `write` and `prune` serialize their read-modify-write operation under a per-store POSIX advisory lock at `checkpoints/.semantic-store.lock`, then rewrite through a temp file, file fsync, atomic `os.replace`, and parent-directory fsync. Threads are also serialized in-process; platforms without `fcntl` do not receive the cross-process guarantee. Successful sync calls do not guarantee survival under every filesystem/device power-loss mode. `fact` may carry `confidence` in [0.0, 1.0]; absent means 1.0. `query` matches lowercase word tokens of `statement`, ordered by matched-term count, then confidence, then id; returned facts carry `id`, `statement`, `source`, `confidence`. `prune` returns `(ids_removed, count)`.

**Outputs:** `write` returns the stored fact's id; `get` returns a copy of the exact fact with `id`, `statement`, `source`, and `confidence`, or `None` if the id is unknown; `query` returns up to `k` facts ordered by relevance then source confidence; `contains` reports whether an exact statement is already stored; `prune` returns the ids of facts removed (confidence below `threshold`) and the count.

`fingerprint()` returns the fact count and SHA-256 of the canonical JSON encoding of the complete ordered store. It returns no mutable records. The summary is cached while the store file identity, modification time, and size are unchanged; atomic replacement by `write` or `prune` invalidates the cache.

Fact IDs increase from the highest retained numeric ID, so pruning does not reuse an identifier. A duplicate existing ID is reported as a corrupt store rather than silently extended.

**Failure modes:** `fact` without a usable `source` is rejected — ValueError, nothing stored; `get` with an empty or non-string id (ValueError); `k <= 0` (ValueError); empty or non-string `statement` (ValueError); threshold outside [0.0, 1.0] (ValueError); duplicate fact IDs, unreadable or malformed store, or file/directory synchronization failure (OSError/ValueError propagates; checkpointed callers roll back before retry).

**Invariant:** Every fact carries a source id or is rejected. There is no code path that stores a fact whose `source` is missing, empty, or None, every stored fact can be resolved back to that id, and exact duplicate detection never changes provenance.

`fingerprint()` is a pure observation: it does not rewrite or expose the store.
