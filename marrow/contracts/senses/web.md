# senses/web.md

**Purpose:** Read a web page as text under hard limits.

**Signature:** `fetch(url) -> text`

**Inputs:** `url` — http or https URL string.

**Outputs:** `text` — decoded response body as str.

**Limits:** 10-second timeout, 2048-character URL cap (checked before any request), 1,000,000-byte body cap. Only the status-2xx body is read, and only after the content-type is accepted: `text/*` or `application/json`. The body is read as cap+1 bytes so an over-cap response is detected and thrown away rather than returned truncated; `urllib` follows redirects and raises `HTTPError` for non-2xx itself. Decoding uses the declared charset, falling back to UTF-8 with replacement, because a wrong charset must not turn a readable page into an exception.

**Failure modes:** non-http(s) scheme, or a URL over the length cap (ValueError, before any request); timeout exceeded (TimeoutError); body over the size cap (ValueError, truncated read discarded); content-type not `text/*` or `application/json` (ValueError); non-2xx status (HTTPError).

**Invariant:** Timeout, size cap, content-type check. No fetch completes without a finite timeout, no body larger than the cap is ever returned, and nothing is returned before its content-type has been accepted.
