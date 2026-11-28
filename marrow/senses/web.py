"""Read a web page as text under hard limits. Contract: contracts/senses/web.md"""

import urllib.request
from urllib.parse import urlparse

TIMEOUT_SECONDS = 10
MAX_URL_LENGTH = 2048
MAX_BYTES = 1_000_000

_ALLOWED_SCHEMES = ("http", "https")
_TEXT_TYPES = ("application/json",)


def fetch(url):
    """Body of `url` as text, or raise; never returns part of an over-cap body."""
    _check_url(url)

    request = urllib.request.Request(url, headers={"User-Agent": "marrow/1.0"})
    # Finite timeout: no fetch can hang. Non-2xx raises HTTPError from urlopen.
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        charset = _accept_type(response.headers.get("Content-Type", ""))
        body = response.read(MAX_BYTES + 1)

    if len(body) > MAX_BYTES:
        raise ValueError(f"body over the {MAX_BYTES}-byte cap; the read was discarded")
    return body.decode(charset or "utf-8", errors="replace")


def _check_url(url):
    if not isinstance(url, str):
        raise ValueError(f"url must be a string, got {type(url).__name__}")
    if len(url) > MAX_URL_LENGTH:
        raise ValueError(f"url is longer than the {MAX_URL_LENGTH}-character cap")
    parsed = urlparse(url)
    if parsed.scheme not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise ValueError(f"only http and https urls are fetched, got {url!r}")


def _accept_type(content_type):
    """Charset of an acceptable content type; ValueError for anything else."""
    mime, _, params = (content_type or "").partition(";")
    mime = mime.strip().lower()
    if not mime.startswith("text/") and mime not in _TEXT_TYPES:
        raise ValueError(f"content-type {mime or '(missing)'} is not text or json")

    charset = None
    for param in params.split(";"):
        name, _, value = param.partition("=")
        if name.strip().lower() == "charset" and value.strip():
            charset = value.strip().strip('"')
    return charset
