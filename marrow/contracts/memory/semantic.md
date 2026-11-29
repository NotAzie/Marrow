# memory/semantic.md

**Purpose:** Store durable facts, each traceable to where it came from.

**Signature:** `write(fact, source) -> fact_id`, `get(fact_id) -> fact | None`, `query(terms, k)`, `contains(statement)`, `prune(threshold)`

**Inputs:** `fact` — JSON-native statement; `source` — non-empty source id (episodic entry id, URL, arxiv id, or user message id); `fact_id` — non-empty stored fact id; `terms` — list of search terms; `k` — int > 0 max results; `statement` — exact non-empty fact statement; `threshold` — float confidence floor in [0.0, 1.0].

**Store:** `$MARROW_DATA/semantic.json`, default `marrow/data/semantic.json`; rewritten atomically through a temp file and `os.replace` on `write` and `prune`. `fact` may carry `confidence` in [0.0, 1.0]; absent means 1.0. `query` matches lowercase word tokens of `statement`, ordered by matched-term count, then confidence, then id; returned facts carry `id`, `statement`, `source`, `confidence`. `prune` returns `(ids_removed, count)`.

**Outputs:** `write` returns the stored fact's id; `get` returns a copy of the exact fact with `id`, `statement`, `source`, and `confidence`, or `None` if the id is unknown; `query` returns up to `k` facts ordered by relevance then source confidence; `contains` reports whether an exact statement is already stored; `prune` returns the ids of facts removed (confidence below `threshold`) and the count.

**Failure modes:** `fact` without a usable `source` is rejected — ValueError, nothing stored; `get` with an empty or non-string id (ValueError); `k <= 0` (ValueError); empty or non-string `statement` (ValueError); threshold outside [0.0, 1.0] (ValueError).

**Invariant:** Every fact carries a source id or is rejected. There is no code path that stores a fact whose `source` is missing, empty, or None, every stored fact can be resolved back to that id, and exact duplicate detection never changes provenance.
