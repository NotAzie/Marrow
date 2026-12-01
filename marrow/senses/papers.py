"""arXiv search and retrieval. Contract: contracts/senses/papers.md"""

import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

API_URL = "https://export.arxiv.org/api/query"
PDF_URL = "https://arxiv.org/pdf/"
ARXIV_HOSTS = frozenset({"arxiv.org", "export.arxiv.org"})
USER_AGENT = "marrow/1.0 (arxiv client; one request at a time)"

TIMEOUT_SECONDS = 20
MAX_BYTES = 20_000_000
MAX_RESULTS = 10
MAX_HTTP_RETRIES = 3
HTTP_RETRY_BASE_SECONDS = 1.0

# arXiv asks for at most one request every three seconds.
RATE_LIMIT_SECONDS = 3.0

_NEW_ID = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")
_OLD_ID = re.compile(r"^[a-z-]+(\.[A-Z]{2})?/\d{7}(v\d+)?$")
_ATOM = "{http://www.w3.org/2005/Atom}"

_last_request = None


def search(q):
    """Up to `MAX_RESULTS` arXiv ids matching `q`, newest first."""
    # Contract signature: search(q) -> ids
    return search_page(q, 0)


def search_page(q, start):
    # Contract signature: search_page(q, start) -> ids
    if not isinstance(q, str) or not q.strip():
        raise ValueError("q must be a non-empty query string")
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError("start must be an int >= 0")

    url = API_URL + "?" + urllib.parse.urlencode(
        {
            "search_query": f"all:{q.strip()}",
            "start": start,
            "max_results": MAX_RESULTS,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    body = _get(url, "application/atom+xml")

    try:
        feed = ET.fromstring(body)
    except ET.ParseError as exc:
        raise ValueError(f"arXiv returned malformed Atom: {exc}") from exc

    ids = []
    for entry in feed.findall(_ATOM + "entry"):
        identifier = (entry.findtext(_ATOM + "id") or "").strip()
        if "/abs/" in identifier:
            ids.append(identifier.split("/abs/", 1)[1])
    return ids


def fetch(id):
    """The PDF bytes for an arXiv `id`; anything that is not a PDF is refused."""
    arxiv_id = _check_id(id)
    body = _get(PDF_URL + urllib.parse.quote(arxiv_id), "application/pdf")
    if not body.startswith(b"%PDF-"):
        raise ValueError(f"arXiv returned a non-PDF payload for {arxiv_id}")
    return body


def _check_id(id):
    if not isinstance(id, str):
        raise ValueError(f"an arXiv id must be a string, got {type(id).__name__}")
    arxiv_id = id.strip()
    if not (_NEW_ID.match(arxiv_id) or _OLD_ID.match(arxiv_id)):
        raise ValueError(f"{id!r} is not an arXiv id (expected e.g. 2401.01234 or 2401.01234v2)")
    return arxiv_id


def _get(url, accept):
    host = urllib.parse.urlparse(url).hostname
    if host not in ARXIV_HOSTS:
        raise RuntimeError(f"refusing to contact {host!r}: this module talks to arXiv only")

    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    last_error = None
    for attempt in range(MAX_HTTP_RETRIES):
        _respect_rate_limit()
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                body = response.read(MAX_BYTES + 1)
            break
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code != 429 or attempt == MAX_HTTP_RETRIES - 1:
                raise
            exc.close()
            elapsed = time.monotonic() - _last_request
            retry_delay = max(
                HTTP_RETRY_BASE_SECONDS * (2 ** attempt),
                RATE_LIMIT_SECONDS - elapsed,
            )
            time.sleep(max(0.0, retry_delay))
    else:
        raise last_error

    if len(body) > MAX_BYTES:
        raise ValueError(f"payload over the {MAX_BYTES}-byte cap; the read was discarded")
    return body


def _respect_rate_limit():
    """Refuse locally rather than send a request sooner than arXiv allows."""
    global _last_request
    now = time.monotonic()
    if _last_request is not None and now - _last_request < RATE_LIMIT_SECONDS:
        wait = RATE_LIMIT_SECONDS - (now - _last_request)
        raise RuntimeError(f"arXiv rate limit: wait {wait:.1f}s before the next request")
    _last_request = now
