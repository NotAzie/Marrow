# senses/papers.md

**Purpose:** Find and download papers, from arXiv only.

**Signature:** `search(q) -> ids`, `search_page(q, start) -> ids`, `fetch(id) -> pdf_bytes`

**Inputs:** `q` — query string; `start` — non-negative result offset; `id` — arXiv identifier (e.g. `2401.01234` or `2401.01234v2`).

**Outputs:** `search` returns the first page of arXiv ids; `search_page` returns up to `MAX_RESULTS` (10) ids newest first, beginning at `start`; `fetch` returns the raw PDF bytes.

**Model:** both functions build their URL from constants — `https://export.arxiv.org/api/query` and `https://arxiv.org/pdf/` — and `_get` refuses any other host outright, so there is no parameter through which another host could be reached. `search` is `search_page(q, 0)`. `search_page` quotes the query into `all:<q>`, requests the supplied `start` offset and `MAX_RESULTS` page size, sorts by `submittedDate` descending, and parses the Atom feed's `<entry><id>` values after the last `/abs/`. `fetch` accepts only a bare arXiv id: new style `2401.01234`/`2401.01234v2`, or old style `hep-th/9901001`. Anything URL-shaped is rejected rather than parsed, before any request.

Every request has a 20-second timeout, a 20 MB cap (`MAX_BYTES`, read as cap+1 so an over-cap payload is discarded), a User-Agent naming the client, and the rate limiter: `RATE_LIMIT_SECONDS` = 3.0 between requests, counted from `time.monotonic` and refused **locally** with `RuntimeError` instead of being sent early. A 429 may be retried up to `MAX_HTTP_RETRIES`; every retry passes through the same limiter and its exponential delay is extended as needed to respect the three-second interval. Retryable error bodies are closed before waiting; other HTTP errors propagate without retry so callers may inspect their response.

**Failure modes:** non-arXiv id or URL, empty/non-string query, or invalid `start` (ValueError — rejected before any request); rate limit exceeded (RuntimeError, request refused locally, not sent); network failure (OSError/HTTPError propagates); non-PDF payload (ValueError); malformed Atom from the API (ValueError); payload over the cap (ValueError, read discarded).

**Invariant:** arXiv only, rate-limited. The only hosts ever contacted are `arxiv.org` and its `export.arxiv.org` API host, and consecutive requests are spaced to respect arXiv's stated rate limit.
